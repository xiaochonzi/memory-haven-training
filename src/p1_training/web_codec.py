"""Lossy-but-visually-lossless compact ``GVA3`` codec for triangle-bound Gaussian avatars.

``GVA2`` stores 60 float32 per splat (240 B). ``GVA3`` keeps local positions in float32 and
quantizes the rest (80 B/splat, ~3x smaller), decoded back to float32 by ``flameAvatar.ts``:

=========  ========================  ===========================================
Section    Encoding                  Notes
=========  ========================  ===========================================
xyz        float32 x3                exact (outer anchors carry large offsets)
rot        float16 x4                unit quaternion (w, x, y, z)
scale      float16 x3                natural log of the local activated scale
opacity    uint8                     ``round(alpha * 255)``
dc         float16 x3                raw SH0 coefficients
sh_rest    int8 x45                  channel-major, per-coefficient abs-max scale
binding    uint16                    triangle index (``nf <= 65535``)
=========  ========================  ===========================================

Header (80 B): ``b"GVA3" | n u32 | nf u32 | flags u32 | sh_absmax float32[15] | pad``.
Every section is zero-padded to a 4-byte boundary.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from p1_training.enums import Gva3Const, Gvb1Const, WebBinaryMagic

GVA_HEADER_BYTES: int = 16
GVA2_FLOATS_PER_SPLAT: int = 60
GVA1_FLOATS_PER_SPLAT: int = 24
MIN_SH_ABSMAX: float = 1e-8
MIN_LOCAL_SCALE: float = 1e-12


@dataclass(frozen=True, slots=True)
class GaussianAvatarArrays:
    """Decoded per-splat triangle-bound Gaussian attributes (float32 unless noted)."""

    local_xyz: NDArray[np.float32]
    local_rot_wxyz: NDArray[np.float32]
    local_scale: NDArray[np.float32]
    opacity: NDArray[np.float32]
    dc: NDArray[np.float32]
    sh_rest_channel_major: NDArray[np.float32]
    binding: NDArray[np.int32]
    num_faces: int

    @property
    def count(self) -> int:
        """Return the number of splats."""
        return int(self.local_xyz.shape[0])


@dataclass(frozen=True, slots=True)
class Gva3CompressionReport:
    """Size and worst-case quantization error report of a ``GVA2`` -> ``GVA3`` conversion."""

    splat_count: int
    pruned_count: int
    source_bytes: int
    compact_bytes: int
    max_rot_abs_err: float
    max_scale_rel_err: float
    max_opacity_abs_err: float
    max_dc_abs_err: float
    max_sh_abs_err: float

    @property
    def ratio(self) -> float:
        """Return compact / source size ratio."""
        return self.compact_bytes / max(1, self.source_bytes)


def _pad4(raw: bytes) -> bytes:
    """Zero-pad ``raw`` to a multiple of 4 bytes."""
    return raw + b"\x00" * ((-len(raw)) % 4)


def _read(buf: bytes, offset: int, count: int, dtype: str) -> tuple[NDArray[np.generic], int]:
    """Read ``count`` items of ``dtype`` at ``offset`` and return them with the padded end."""
    arr = np.frombuffer(buf, dtype=dtype, count=count, offset=offset)
    end = offset + arr.nbytes
    return arr, end + ((-end) % 4)


def decode_gv_avatar_bytes(buf: bytes) -> GaussianAvatarArrays:
    """Decode ``GVA2`` or ``GVA3`` bytes into float32 attribute arrays."""
    magic = buf[:4].decode("ascii", errors="replace")
    n, nf, flags = struct.unpack("<3I", buf[4:16])
    if magic == WebBinaryMagic.GV_AVATAR_SH3.value:
        off = GVA_HEADER_BYTES

        def take(k: int, dtype: str = "<f4") -> NDArray[np.generic]:
            nonlocal off
            arr = np.frombuffer(buf, dtype=dtype, count=n * k, offset=off).reshape(n, k)
            off += n * k * 4
            return arr

        xyz = take(3)
        rot = take(4)
        scale = take(3)
        opacity = take(1).reshape(n)
        dc = take(3)
        sh = take(45)
        binding = take(1, "<i4").reshape(n)
        return GaussianAvatarArrays(
            local_xyz=np.asarray(xyz, dtype=np.float32),
            local_rot_wxyz=np.asarray(rot, dtype=np.float32),
            local_scale=np.asarray(scale, dtype=np.float32),
            opacity=np.asarray(opacity, dtype=np.float32),
            dc=np.asarray(dc, dtype=np.float32),
            sh_rest_channel_major=np.asarray(sh, dtype=np.float32),
            binding=np.asarray(binding, dtype=np.int32),
            num_faces=int(nf),
        )
    if magic != WebBinaryMagic.GV_AVATAR_COMPACT.value:
        msg = f"Unsupported gv_avatar magic {magic!r} (expected GVA2 or GVA3)"
        raise ValueError(msg)

    n_coef = int(Gva3Const.SH_COEFFS_PER_CHANNEL)
    absmax = np.frombuffer(buf, dtype="<f4", count=n_coef, offset=GVA_HEADER_BYTES)
    off = int(Gva3Const.HEADER_BYTES)
    xyz_raw, off = _read(buf, off, n * 3, "<f4")
    rot_raw, off = _read(buf, off, n * 4, "<f2")
    scale_raw, off = _read(buf, off, n * 3, "<f2")
    op_raw, off = _read(buf, off, n, "u1")
    dc_raw, off = _read(buf, off, n * 3, "<f2")
    sh_raw, off = _read(buf, off, n * 45, "i1")
    bind_raw, _ = _read(buf, off, n, "<u2")

    scale = scale_raw.astype(np.float32).reshape(n, 3)
    if flags & int(Gva3Const.FLAG_LOG_SCALE):
        scale = np.exp(scale)
    sh_scale = np.tile(absmax / float(Gva3Const.SH_INT8_MAX), 3).astype(np.float32)
    return GaussianAvatarArrays(
        local_xyz=xyz_raw.astype(np.float32).reshape(n, 3),
        local_rot_wxyz=rot_raw.astype(np.float32).reshape(n, 4),
        local_scale=scale.astype(np.float32),
        opacity=(op_raw.astype(np.float32) / float(Gva3Const.OPACITY_U8_MAX)).reshape(n),
        dc=dc_raw.astype(np.float32).reshape(n, 3),
        sh_rest_channel_major=sh_raw.astype(np.float32).reshape(n, 45) * sh_scale[None, :],
        binding=bind_raw.astype(np.int32).reshape(n),
        num_faces=int(nf),
    )


def prune_low_opacity(
    arrays: GaussianAvatarArrays, min_opacity: float
) -> tuple[GaussianAvatarArrays, int]:
    """Drop splats whose activated opacity is below ``min_opacity``; return pruned count."""
    keep = arrays.opacity >= float(min_opacity)
    pruned = int(arrays.count - int(np.count_nonzero(keep)))
    if pruned == 0:
        return arrays, 0
    return (
        GaussianAvatarArrays(
            local_xyz=arrays.local_xyz[keep],
            local_rot_wxyz=arrays.local_rot_wxyz[keep],
            local_scale=arrays.local_scale[keep],
            opacity=arrays.opacity[keep],
            dc=arrays.dc[keep],
            sh_rest_channel_major=arrays.sh_rest_channel_major[keep],
            binding=arrays.binding[keep],
            num_faces=arrays.num_faces,
        ),
        pruned,
    )


def encode_gva3_bytes(arrays: GaussianAvatarArrays) -> bytes:
    """Quantize ``arrays`` into compact ``GVA3`` bytes."""
    n = arrays.count
    if arrays.num_faces > int(Gva3Const.MAX_U16_FACE_INDEX):
        msg = f"GVA3 uint16 binding supports <= 65535 faces, got {arrays.num_faces}"
        raise ValueError(msg)
    n_coef = int(Gva3Const.SH_COEFFS_PER_CHANNEL)
    sh = arrays.sh_rest_channel_major.reshape(n, 3, n_coef)
    absmax = np.maximum(np.abs(sh).max(axis=(0, 1)), MIN_SH_ABSMAX).astype("<f4")
    q_max = float(Gva3Const.SH_INT8_MAX)
    sh_q = np.clip(np.rint(sh / absmax[None, None, :] * q_max), -q_max, q_max).astype("i1")

    rot = arrays.local_rot_wxyz / np.maximum(
        np.linalg.norm(arrays.local_rot_wxyz, axis=1, keepdims=True), MIN_LOCAL_SCALE
    )
    log_scale = np.log(np.maximum(arrays.local_scale, MIN_LOCAL_SCALE))
    op_max = float(Gva3Const.OPACITY_U8_MAX)
    opacity_q = np.clip(np.rint(arrays.opacity * op_max), 0, op_max).astype("u1")

    header = WebBinaryMagic.GV_AVATAR_COMPACT.value.encode("ascii") + struct.pack(
        "<3I", n, arrays.num_faces, int(Gva3Const.FLAG_LOG_SCALE)
    )
    header += bytes(absmax.tobytes())
    header += b"\x00" * (int(Gva3Const.HEADER_BYTES) - len(header))
    sections: list[bytes] = [
        np.ascontiguousarray(arrays.local_xyz, dtype="<f4").tobytes(),
        np.ascontiguousarray(rot, dtype="<f2").tobytes(),
        np.ascontiguousarray(log_scale, dtype="<f2").tobytes(),
        opacity_q.tobytes(),
        np.ascontiguousarray(arrays.dc, dtype="<f2").tobytes(),
        np.ascontiguousarray(sh_q.reshape(n, 45)).tobytes(),
        np.ascontiguousarray(arrays.binding, dtype="<u2").tobytes(),
    ]
    return header + b"".join(_pad4(s) for s in sections)


def compress_gv_avatar_bytes(
    source: bytes, min_opacity: float = 0.0
) -> tuple[bytes, Gva3CompressionReport]:
    """Convert ``GVA2``/``GVA3`` bytes to ``GVA3`` and report worst-case quantization error."""
    decoded = decode_gv_avatar_bytes(source)
    pruned_arrays, pruned = prune_low_opacity(decoded, min_opacity)
    compact = encode_gva3_bytes(pruned_arrays)
    back = decode_gv_avatar_bytes(compact)
    ref = pruned_arrays
    ref_rot = ref.local_rot_wxyz / np.maximum(
        np.linalg.norm(ref.local_rot_wxyz, axis=1, keepdims=True), MIN_LOCAL_SCALE
    )
    report = Gva3CompressionReport(
        splat_count=back.count,
        pruned_count=pruned,
        source_bytes=len(source),
        compact_bytes=len(compact),
        max_rot_abs_err=float(np.abs(back.local_rot_wxyz - ref_rot).max(initial=0.0)),
        max_scale_rel_err=float(
            (np.abs(back.local_scale - ref.local_scale) / np.maximum(ref.local_scale, 1e-12)).max(
                initial=0.0
            )
        ),
        max_opacity_abs_err=float(np.abs(back.opacity - ref.opacity).max(initial=0.0)),
        max_dc_abs_err=float(np.abs(back.dc - ref.dc).max(initial=0.0)),
        max_sh_abs_err=float(
            np.abs(back.sh_rest_channel_major - ref.sh_rest_channel_major).max(initial=0.0)
        ),
    )
    return compact, report


def compress_gv_avatar_file(
    source_path: Path,
    output_path: Path,
    *,
    backup_path: Path | None = None,
    min_opacity: float = 0.0,
) -> Gva3CompressionReport:
    """Compress ``source_path`` to ``GVA3`` at ``output_path`` (optionally backing up source)."""
    source = source_path.read_bytes()
    compact, report = compress_gv_avatar_bytes(source, min_opacity=min_opacity)
    if backup_path is not None and not backup_path.exists():
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_bytes(source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(compact)
    return report


def expected_gva2_size(n_splats: int) -> int:
    """Return the exact ``GVA2`` byte size for ``n_splats``."""
    return GVA_HEADER_BYTES + n_splats * GVA2_FLOATS_PER_SPLAT * 4


def expected_gva3_size(n_splats: int) -> int:
    """Return the exact ``GVA3`` byte size for ``n_splats`` (each section 4-byte padded)."""

    def pad(nbytes: int) -> int:
        return nbytes + ((-nbytes) % 4)

    n_sh = 3 * int(Gva3Const.SH_COEFFS_PER_CHANNEL)
    return (
        int(Gva3Const.HEADER_BYTES)
        + sum(pad(x) for x in (n_splats * 12, n_splats * 8, n_splats * 6, n_splats, n_splats * 6))
        + pad(n_splats * n_sh)
        + pad(n_splats * 2)
    )


@dataclass(frozen=True, slots=True)
class ReducedBlendshapesData:
    """Sparse per-splat reduced Gaussian blendshape deltas and tiny expression MLP weights."""

    total_splats: int
    active_indices: NDArray[np.uint32]
    dxyz: NDArray[np.float32]
    ddc: NDArray[np.float32]
    mlp_w1: NDArray[np.float32]
    mlp_b1: NDArray[np.float32]
    mlp_w2: NDArray[np.float32]
    mlp_b2: NDArray[np.float32]

    @property
    def n_active(self) -> int:
        """Return the count of active blendshape splats."""
        return int(self.active_indices.shape[0])

    @property
    def num_bases(self) -> int:
        """Return the number of reduced blendshape bases K."""
        return int(self.mlp_w2.shape[0])

    @property
    def cond_dim(self) -> int:
        """Return the input conditioning dimension C (expr + jaw_pose)."""
        return int(self.mlp_w1.shape[1])

    @property
    def hidden_dim(self) -> int:
        """Return the MLP hidden layer width H."""
        return int(self.mlp_w1.shape[0])


def encode_gvb1_bytes(data: ReducedBlendshapesData) -> bytes:
    """Encode sparse reduced Gaussian blendshapes and MLP weights into compact ``GVB1`` bytes."""
    m = data.n_active
    k = data.num_bases
    c = data.cond_dim
    h = data.hidden_dim
    if data.dxyz.shape != (m, k, 3) or data.ddc.shape != (m, k, 3):
        msg = f"Expected dxyz/ddc shape ({m}, {k}, 3), got {data.dxyz.shape} and {data.ddc.shape}"
        raise ValueError(msg)
    if data.mlp_w1.shape != (h, c) or data.mlp_b1.shape != (h,):
        msg = f"Unexpected MLP layer 1 shapes: w1={data.mlp_w1.shape}, b1={data.mlp_b1.shape}"
        raise ValueError(msg)
    if data.mlp_w2.shape != (k, h) or data.mlp_b2.shape != (k,):
        msg = f"Unexpected MLP layer 2 shapes: w2={data.mlp_w2.shape}, b2={data.mlp_b2.shape}"
        raise ValueError(msg)

    q_max = float(Gvb1Const.INT8_MAX)
    if m > 0:
        dxyz_scale = np.maximum(np.abs(data.dxyz).max(axis=(0, 2)), MIN_SH_ABSMAX).astype("<f4")
        ddc_scale = np.maximum(np.abs(data.ddc).max(axis=(0, 2)), MIN_SH_ABSMAX).astype("<f4")
        dxyz_q = np.clip(
            np.rint(data.dxyz / dxyz_scale[None, :, None] * q_max), -q_max, q_max
        ).astype("i1")
        ddc_q = np.clip(np.rint(data.ddc / ddc_scale[None, :, None] * q_max), -q_max, q_max).astype(
            "i1"
        )
    else:
        dxyz_scale = np.full((k,), MIN_SH_ABSMAX, dtype="<f4")
        ddc_scale = np.full((k,), MIN_SH_ABSMAX, dtype="<f4")
        dxyz_q = np.zeros((0, k, 3), dtype="i1")
        ddc_q = np.zeros((0, k, 3), dtype="i1")

    header = WebBinaryMagic.GV_BLENDSHAPES.value.encode("ascii") + struct.pack(
        "<6I", data.total_splats, m, k, c, h, 0
    )
    header += b"\x00" * (int(Gvb1Const.HEADER_BYTES) - len(header))
    sections: list[bytes] = [
        np.ascontiguousarray(dxyz_scale, dtype="<f4").tobytes(),
        np.ascontiguousarray(ddc_scale, dtype="<f4").tobytes(),
        np.ascontiguousarray(data.mlp_w1, dtype="<f4").tobytes(),
        np.ascontiguousarray(data.mlp_b1, dtype="<f4").tobytes(),
        np.ascontiguousarray(data.mlp_w2, dtype="<f4").tobytes(),
        np.ascontiguousarray(data.mlp_b2, dtype="<f4").tobytes(),
        np.ascontiguousarray(data.active_indices, dtype="<u4").tobytes(),
        np.ascontiguousarray(dxyz_q).tobytes(),
        np.ascontiguousarray(ddc_q).tobytes(),
    ]
    return header + b"".join(_pad4(s) for s in sections)


def decode_gvb1_bytes(buf: bytes) -> ReducedBlendshapesData:
    """Decode compact ``GVB1`` bytes into float32 blendshape arrays and MLP weights."""
    magic = buf[:4].decode("ascii", errors="replace")
    if magic != WebBinaryMagic.GV_BLENDSHAPES.value:
        msg = f"Unsupported gv_blendshapes magic {magic!r} (expected GVB1)"
        raise ValueError(msg)
    total_splats, m, k, c, h, _flags = struct.unpack("<6I", buf[4:28])
    off = int(Gvb1Const.HEADER_BYTES)
    dxyz_scale_raw, off = _read(buf, off, k, "<f4")
    ddc_scale_raw, off = _read(buf, off, k, "<f4")
    w1_raw, off = _read(buf, off, h * c, "<f4")
    b1_raw, off = _read(buf, off, h, "<f4")
    w2_raw, off = _read(buf, off, k * h, "<f4")
    b2_raw, off = _read(buf, off, k, "<f4")
    idx_raw, off = _read(buf, off, m, "<u4")
    dxyz_q_raw, off = _read(buf, off, m * k * 3, "i1")
    ddc_q_raw, _ = _read(buf, off, m * k * 3, "i1")

    q_max = float(Gvb1Const.INT8_MAX)
    dxyz_scale = dxyz_scale_raw.astype(np.float32).reshape(1, k, 1)
    ddc_scale = ddc_scale_raw.astype(np.float32).reshape(1, k, 1)
    dxyz = (dxyz_q_raw.astype(np.float32).reshape(m, k, 3) / q_max) * dxyz_scale
    ddc = (ddc_q_raw.astype(np.float32).reshape(m, k, 3) / q_max) * ddc_scale
    return ReducedBlendshapesData(
        total_splats=int(total_splats),
        active_indices=idx_raw.astype(np.uint32).reshape(m),
        dxyz=dxyz.astype(np.float32),
        ddc=ddc.astype(np.float32),
        mlp_w1=w1_raw.astype(np.float32).reshape(h, c),
        mlp_b1=b1_raw.astype(np.float32).reshape(h),
        mlp_w2=w2_raw.astype(np.float32).reshape(k, h),
        mlp_b2=b2_raw.astype(np.float32).reshape(k),
    )


def expected_gvb1_size(n_active: int, num_bases: int, cond_dim: int, hidden_dim: int) -> int:
    """Return the exact ``GVB1`` byte size for the given blendshape dimensions."""

    def pad(nbytes: int) -> int:
        return nbytes + ((-nbytes) % 4)

    return (
        int(Gvb1Const.HEADER_BYTES)
        + pad(num_bases * 4)
        + pad(num_bases * 4)
        + pad(hidden_dim * cond_dim * 4)
        + pad(hidden_dim * 4)
        + pad(num_bases * hidden_dim * 4)
        + pad(num_bases * 4)
        + pad(n_active * 4)
        + pad(n_active * num_bases * 3)
        + pad(n_active * num_bases * 3)
    )
