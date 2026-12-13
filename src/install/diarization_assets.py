"""Provision and verify pinned local ONNX diarization assets (P4)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str], None] | None

_CHUNK_BYTES = 1024 * 1024
_DOWNLOAD_TIMEOUT_S = 120.0
_MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class DiarizationModelArtifact:
    """Pinned model artifact metadata with provenance, checksums and license."""

    name: str
    role: Literal["segmentation", "embedding"]
    version: str
    url: str
    archive_filename: str
    extracted_relpath: str
    sha256: str | None
    extracted_sha256: str | None
    upstream_repo: str
    license: str
    terms_note: str


SHERPA_SEGMENTATION_ARTIFACT = DiarizationModelArtifact(
    name="pyannote-segmentation-3-0",
    role="segmentation",
    version="speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
    ),
    archive_filename="sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    extracted_relpath="sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
    sha256="24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
    extracted_sha256="220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    upstream_repo="pyannote/segmentation-3.0",
    license="MIT",
    terms_note=(
        "MIT-licensed weights converted to ONNX by k2-fsa/sherpa-onnx (Apache-2.0); "
        "upstream pyannote/segmentation-3.0 retains attribution/user-condition notice."
    ),
)

SHERPA_EMBEDDING_ARTIFACT = DiarizationModelArtifact(
    name="3dspeaker-campplus-en-voxceleb-16k",
    role="embedding",
    version="speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
    ),
    archive_filename="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    extracted_relpath="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    sha256="98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5",
    extracted_sha256="98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5",
    upstream_repo="iic/speech_campplus_sv_en_voxceleb_16k",
    license="Apache-2.0",
    terms_note=(
        "Alibaba DAMO 3D-Speaker CAM++ VoxCeleb 16 kHz speaker embedding model; "
        "Apache-2.0 commercial-friendly weights."
    ),
)

SHERPA_ONNX_DEFAULT_COMBO: tuple[DiarizationModelArtifact, DiarizationModelArtifact] = (
    SHERPA_SEGMENTATION_ARTIFACT,
    SHERPA_EMBEDDING_ARTIFACT,
)


@dataclass(frozen=True)
class SherpaDiarizationModelPaths:
    """Resolved local filesystem paths for Sherpa-ONNX diarization weights."""

    root_dir: Path
    segmentation_model: Path
    embedding_model: Path
    manifest_path: Path


@dataclass
class DiarizationAssetStep:
    """Single step outcome recorded during ONNX asset provisioning."""

    name: str
    ok: bool
    message: str
    detail: str = ""


@dataclass
class DiarizationAssetReport:
    """Aggregate report from local ONNX diarization provisioning."""

    root_dir: str
    manifest_path: str
    steps: list[DiarizationAssetStep] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(step.ok for step in self.steps)

    def add(self, name: str, ok: bool, message: str, detail: str = "") -> None:
        self.steps.append(DiarizationAssetStep(name=name, ok=ok, message=message, detail=detail))


def default_diarization_cache_dir(root: Path | None = None) -> Path:
    """Return local gitignored directory for Sherpa-ONNX diarization weights."""
    env_dir = (os.getenv("SHERPA_ONNX_DIARIZATION_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    base = root if root is not None else Path.cwd()
    return base / "cache" / "diarization" / "sherpa-onnx"


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> bool:
    """Return True when *path* matches the expected SHA-256 hex digest."""
    expected_norm = expected.strip().lower()
    if not expected_norm or not path.is_file():
        return False
    actual = compute_sha256(path).lower()
    return hmac.compare_digest(actual, expected_norm)


def _safe_extract_tar_bz2(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a .tar.bz2 archive into *dest_dir* (blocks traversal/links)."""
    resolved_dest = dest_dir.resolve()
    with tarfile.open(archive_path, mode="r:bz2") as tf:
        members = tf.getmembers()
        for member in members:
            member_path = Path(member.name)
            if member_path.is_absolute():
                raise ValueError(f"Unsafe absolute archive member path: {member.name}")
            target = (resolved_dest / member_path).resolve()
            try:
                target.relative_to(resolved_dest)
            except ValueError as exc:
                raise ValueError(f"Unsafe path traversal in archive member: {member.name}") from exc
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported non-regular archive member: {member.name}")

        for member in members:
            target = (resolved_dest / member.name).resolve()
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                raise ValueError(f"Could not extract file stream for archive member: {member.name}")
            with src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=_CHUNK_BYTES)


def _log(progress: ProgressCallback, message: str) -> None:
    logger.info(message)
    if progress is not None:
        progress(message)


def resolve_sherpa_diarization_paths(
    model_dir: Path | str | None = None,
    *,
    verify_checksums: bool = False,
) -> SherpaDiarizationModelPaths:
    """Resolve existing local Sherpa-ONNX model paths without network access.

    Raises:
        FileNotFoundError: When required ONNX weights are absent or empty.
        ValueError: When *verify_checksums* is True and a pinned digest mismatches.
    """
    root_dir = Path(model_dir) if model_dir is not None else default_diarization_cache_dir()
    seg_override = (os.getenv("SHERPA_ONNX_SEG_MODEL") or "").strip()
    emb_override = (os.getenv("SHERPA_ONNX_EMB_MODEL") or "").strip()

    seg_path = (
        Path(seg_override)
        if seg_override
        else root_dir / SHERPA_SEGMENTATION_ARTIFACT.extracted_relpath
    )
    emb_path = (
        Path(emb_override)
        if emb_override
        else root_dir / SHERPA_EMBEDDING_ARTIFACT.extracted_relpath
    )

    missing: list[str] = []
    for path in (seg_path, emb_path):
        if not path.is_file() or path.stat().st_size <= 0:
            missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"missing_diarization_weights: {', '.join(missing)}")

    if verify_checksums:
        checks = (
            (SHERPA_SEGMENTATION_ARTIFACT, seg_path, not bool(seg_override)),
            (SHERPA_EMBEDDING_ARTIFACT, emb_path, not bool(emb_override)),
        )
        for artifact, path, is_default_location in checks:
            if (
                is_default_location
                and artifact.extracted_sha256 is not None
                and not verify_sha256(path, artifact.extracted_sha256)
            ):
                raise ValueError(f"checksum_mismatch: {artifact.name} ({path})")

    return SherpaDiarizationModelPaths(
        root_dir=root_dir,
        segmentation_model=seg_path,
        embedding_model=emb_path,
        manifest_path=root_dir / _MANIFEST_FILENAME,
    )


def _download_file(url: str, dest: Path, *, timeout_s: float = _DOWNLOAD_TIMEOUT_S) -> None:
    """Download *url* to *dest* via temporary file and atomic replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{dest.name}.", suffix=".part", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "automatisk-sentimentanalys-p4-provisioner/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(_CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        with suppress(OSError):
            tmp_path.unlink()
        raise


def _provision_artifact(
    artifact: DiarizationModelArtifact,
    root_dir: Path,
    *,
    force: bool = False,
    progress: ProgressCallback = None,
) -> dict[str, Any]:
    """Ensure *artifact* is downloaded, verified, extracted, and summarized."""
    target_path = root_dir / artifact.extracted_relpath
    archive_path = root_dir / artifact.archive_filename
    archive_sha256: str | None = artifact.sha256

    already_ready = (
        not force
        and target_path.is_file()
        and target_path.stat().st_size > 0
        and (
            artifact.extracted_sha256 is None
            or verify_sha256(target_path, artifact.extracted_sha256)
        )
    )
    if already_ready:
        _log(progress, f"Verifierad befintlig modell: {artifact.name}")
    else:
        _log(progress, f"Laddar ner {artifact.name}: {artifact.url}")
        if artifact.archive_filename.endswith(".tar.bz2"):
            _download_file(artifact.url, archive_path)
            try:
                archive_sha256 = compute_sha256(archive_path)
                if artifact.sha256 is not None and not hmac.compare_digest(
                    archive_sha256, artifact.sha256.lower()
                ):
                    raise ValueError(
                        f"checksum_mismatch: archive {artifact.archive_filename} "
                        f"expected {artifact.sha256}, got {archive_sha256}"
                    )
                _safe_extract_tar_bz2(archive_path, root_dir)
            finally:
                with suppress(OSError):
                    archive_path.unlink()
        else:
            _download_file(artifact.url, target_path)
            archive_sha256 = compute_sha256(target_path)
            if artifact.sha256 is not None and not hmac.compare_digest(
                archive_sha256, artifact.sha256.lower()
            ):
                with suppress(OSError):
                    target_path.unlink()
                raise ValueError(
                    f"checksum_mismatch: {artifact.name} expected {artifact.sha256}, "
                    f"got {archive_sha256}"
                )

    if not target_path.is_file() or target_path.stat().st_size <= 0:
        raise FileNotFoundError(f"missing_diarization_weights: {target_path}")

    extracted_sha256 = compute_sha256(target_path)
    if artifact.extracted_sha256 is not None and not hmac.compare_digest(
        extracted_sha256, artifact.extracted_sha256.lower()
    ):
        raise ValueError(
            f"checksum_mismatch: {artifact.extracted_relpath} expected "
            f"{artifact.extracted_sha256}, got {extracted_sha256}"
        )

    return {
        "name": artifact.name,
        "role": artifact.role,
        "version": artifact.version,
        "url": artifact.url,
        "upstream_repo": artifact.upstream_repo,
        "license": artifact.license,
        "terms_note": artifact.terms_note,
        "archive_filename": artifact.archive_filename,
        "archive_sha256": archive_sha256,
        "extracted_relpath": artifact.extracted_relpath,
        "extracted_sha256": extracted_sha256,
        "size_bytes": target_path.stat().st_size,
    }


def download_sherpa_diarization_models(
    model_dir: Path | str | None = None,
    *,
    force: bool = False,
    progress: ProgressCallback = None,
) -> DiarizationAssetReport:
    """Download, verify and record manifest for the pinned Sherpa-ONNX combination."""
    root_dir = Path(model_dir) if model_dir is not None else default_diarization_cache_dir()
    root_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root_dir / _MANIFEST_FILENAME
    report = DiarizationAssetReport(root_dir=str(root_dir), manifest_path=str(manifest_path))

    entries: list[dict[str, Any]] = []
    for artifact in SHERPA_ONNX_DEFAULT_COMBO:
        try:
            entry = _provision_artifact(artifact, root_dir, force=force, progress=progress)
            entries.append(entry)
            report.add(
                artifact.name,
                True,
                f"Redo ({artifact.license})",
                f"sha256={entry['extracted_sha256']}",
            )
        except Exception as exc:
            logger.warning("Failed to provision diarization artifact %s: %s", artifact.name, exc)
            report.add(
                artifact.name,
                False,
                f"Misslyckades ({artifact.name})",
                str(exc),
            )

    if report.ok:
        payload = {
            "schema": "sherpa_onnx_diarization_manifest_v1",
            "generated_at": datetime.now(UTC).isoformat(),
            "root_dir": str(root_dir.resolve()),
            "artifacts": entries,
        }
        manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _log(progress, f"Manifest sparat: {manifest_path}")

    return report


__all__ = [
    "DiarizationAssetReport",
    "DiarizationAssetStep",
    "DiarizationModelArtifact",
    "SHERPA_EMBEDDING_ARTIFACT",
    "SHERPA_ONNX_DEFAULT_COMBO",
    "SHERPA_SEGMENTATION_ARTIFACT",
    "SherpaDiarizationModelPaths",
    "compute_sha256",
    "default_diarization_cache_dir",
    "download_sherpa_diarization_models",
    "resolve_sherpa_diarization_paths",
    "verify_sha256",
]
