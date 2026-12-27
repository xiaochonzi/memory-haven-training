"""Local -> cloud training bundle (``p1-train --stage bundle``) and stage completion markers.

``bundle`` collects exactly the files the CUDA stages need for one subject into a single
``p1_bundle.tar.gz`` with a SHA-256 manifest, so a fresh Colab VM only has to download one file:

* ``orbit/``: ``transforms_train.json``, referenced orbit images (optionally JPEG), ``masks/``,
  ``flame_param/00000.npz``, ``face_rois.json``, ``sparse/0/cameras.txt``
* ``outer/avatar_360.ply``: Stage-E 360 static 3DGS used for the outer shell + skin anchors
* ``face_dynamic/takes/take_XXXX/video.mp4``: dynamic captures (optionally re-encoded H.264)

Stage markers (``<work>/.stage_done/<stage>[__<take>].json``) let ``--stage all`` resume after a
VM disconnect without repeating completed work.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from p1_training.enums import JPEG_SAVE_QUALITY, TrackingConst

BUNDLE_ROOT_NAME: str = "p1_bundle"
BUNDLE_ARCHIVE_NAME: str = "p1_bundle.tar.gz"
BUNDLE_MANIFEST_NAME: str = "bundle_manifest.json"
STAGE_MARKER_DIR: str = ".stage_done"
VIDEO_CRF: int = 18
HASH_CHUNK_BYTES: int = 1 << 20


class BundleFileEntry(BaseModel):
    """One file inside the training bundle."""

    path: str = Field(..., description="Path relative to the bundle root.")
    size: int = Field(..., ge=0, description="File size in bytes.")
    sha256: str = Field(..., description="Hex SHA-256 digest.")


class BundleManifest(BaseModel):
    """Manifest describing a subject training bundle."""

    created_at: str = Field(..., description="UTC ISO timestamp.")
    takes: list[str] = Field(..., description="Dynamic take names included.")
    orbit_frame_count: int = Field(..., ge=0, description="Orbit frames referenced.")
    files: list[BundleFileEntry] = Field(..., description="All files with digests.")
    archive_path: Path = Field(..., description="Path of the produced tar.gz.")
    archive_sha256: str = Field(..., description="SHA-256 of the tar.gz archive.")


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_orbit(orbit_dir: Path, dst: Path, *, orbit_jpeg: bool) -> int:
    """Copy the minimal orbit dataset; returns the number of referenced frames."""
    doc = json.loads((orbit_dir / "transforms_train.json").read_text(encoding="utf-8"))
    frames = doc.get("frames", [])
    (dst / "masks").mkdir(parents=True, exist_ok=True)
    for frame in frames:
        rel = Path(str(frame["file_path"]))
        src_img = orbit_dir / rel
        if orbit_jpeg:
            rel_out = rel.with_suffix(".jpg")
            (dst / rel_out).parent.mkdir(parents=True, exist_ok=True)
            Image.open(src_img).convert("RGB").save(dst / rel_out, quality=JPEG_SAVE_QUALITY)
            frame["file_path"] = str(rel_out)
        else:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst / rel)
        mask_key = frame.get("fg_mask_path")
        if isinstance(mask_key, str) and (orbit_dir / mask_key).is_file():
            (dst / mask_key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(orbit_dir / mask_key, dst / mask_key)
        else:
            mask_name = f"mask_{rel.stem.split('_')[-1]}.png"
            if (orbit_dir / "masks" / mask_name).is_file():
                shutil.copy2(orbit_dir / "masks" / mask_name, dst / "masks" / mask_name)
    (dst / "transforms_train.json").write_text(json.dumps(doc), encoding="utf-8")
    for rel_extra in ("face_rois.json", "sparse/0/cameras.txt"):
        src_extra = orbit_dir / rel_extra
        if src_extra.is_file():
            (dst / rel_extra).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_extra, dst / rel_extra)
    flame_src = orbit_dir / "flame_param" / "00000.npz"
    if not flame_src.is_file():
        msg = f"Orbit static FLAME fit missing: {flame_src} (run --stage orbit-build first)"
        raise FileNotFoundError(msg)
    (dst / "flame_param").mkdir(parents=True, exist_ok=True)
    shutil.copy2(flame_src, dst / "flame_param" / "00000.npz")
    return len(frames)


def _copy_video(src: Path, dst: Path, *, reencode: bool, fps: int) -> None:
    """Copy (or H.264 re-encode at ``fps``) one take video."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if reencode and shutil.which("ffmpeg") is not None:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-vf",
                f"fps={fps}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(VIDEO_CRF),
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(dst),
            ],
            check=True,
        )
    else:
        shutil.copy2(src, dst)


def build_training_bundle(
    *,
    orbit_dir: Path,
    face_dynamic_dir: Path,
    outer_ply: Path,
    takes: list[str],
    output_dir: Path,
    orbit_jpeg: bool = True,
    reencode_video: bool = True,
    fps: int = int(TrackingConst.TRACK_FPS),
) -> BundleManifest:
    """Assemble ``output_dir/p1_bundle.tar.gz`` + manifest for cloud training."""
    if not outer_ply.is_file():
        msg = f"Outer-shell PLY not found: {outer_ply}"
        raise FileNotFoundError(msg)
    root = output_dir / BUNDLE_ROOT_NAME
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    n_orbit = _copy_orbit(orbit_dir, root / "orbit", orbit_jpeg=orbit_jpeg)
    (root / "outer").mkdir()
    shutil.copy2(outer_ply, root / "outer" / "avatar_360.ply")
    for take in takes:
        _copy_video(
            face_dynamic_dir / "takes" / take / "video.mp4",
            root / "face_dynamic" / "takes" / take / "video.mp4",
            reencode=reencode_video,
            fps=fps,
        )

    entries = [
        BundleFileEntry(path=str(p.relative_to(root)), size=p.stat().st_size, sha256=sha256_file(p))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    ]
    pre_manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 (py3.10 target)
        "takes": takes,
        "orbit_frame_count": n_orbit,
        "files": [e.model_dump() for e in entries],
    }
    (root / BUNDLE_MANIFEST_NAME).write_text(json.dumps(pre_manifest, indent=2), encoding="utf-8")

    archive = output_dir / BUNDLE_ARCHIVE_NAME
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(root, arcname=BUNDLE_ROOT_NAME)
    manifest = BundleManifest(
        created_at=str(pre_manifest["created_at"]),
        takes=takes,
        orbit_frame_count=n_orbit,
        files=entries,
        archive_path=archive,
        archive_sha256=sha256_file(archive),
    )
    (output_dir / BUNDLE_MANIFEST_NAME).write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


def verify_bundle(root: Path) -> list[str]:
    """Return relative paths whose size/SHA-256 do not match ``bundle_manifest.json``."""
    doc = json.loads((root / BUNDLE_MANIFEST_NAME).read_text(encoding="utf-8"))
    bad: list[str] = []
    for item in doc["files"]:
        entry = BundleFileEntry.model_validate(item)
        path = root / entry.path
        if (
            not path.is_file()
            or path.stat().st_size != entry.size
            or sha256_file(path) != entry.sha256
        ):
            bad.append(entry.path)
    return bad


def _marker_path(work_dir: Path, stage: str, take: str | None) -> Path:
    """Return the marker file path for ``stage`` (optionally per take)."""
    name = f"{stage}__{take}.json" if take else f"{stage}.json"
    return work_dir / STAGE_MARKER_DIR / name


def is_stage_done(work_dir: Path, stage: str, take: str | None = None) -> bool:
    """True when ``stage`` (for ``take``) completed in a previous run."""
    return _marker_path(work_dir, stage, take).is_file()


def mark_stage_done(work_dir: Path, stage: str, take: str | None = None, **info: str) -> None:
    """Record successful completion of ``stage`` (for ``take``)."""
    path = _marker_path(work_dir, stage, take)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "take": take, "finished_at": datetime.now(timezone.utc).isoformat()}  # noqa: UP017
    payload.update(info)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
