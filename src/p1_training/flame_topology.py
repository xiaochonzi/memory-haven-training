"""Subject- and video-agnostic FLAME-2023 + teeth semantic topology and gaze geometry.

Parses committed static FLAME assets (``head_template_mesh.obj`` and ``uv_masks.npz``) plus
VHAP/GaussianAvatars' fixed procedural teeth indexing (vertices ``5023..5142``, triangles
``9976..10143``) using pure NumPy so topological partitioning works identically on CPU unit tests
and GPU training servers without hardcoded subject millimeter boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from p1_training.enums import FlameTopologyConst
from p1_training.paths import FLAME_ASSETS_DIR

BASE_FLAME_NUM_VERTS: int = 5023
BASE_FLAME_NUM_FACES: int = 9976
UPPER_TEETH_FACE_START: int = 9976
UPPER_TEETH_FACE_END: int = 10060
UPPER_TEETH_LABIAL_END: int = 10004
LOWER_TEETH_FACE_START: int = 10060
LOWER_TEETH_FACE_END: int = 10144
LOWER_TEETH_LABIAL_END: int = 10088

# Exact topological vertex rings from FlameMask.create_custom_mask in src/vhap/model/flame.py
LIP_OUTSIDE_RING_UPPER_VIDS: tuple[int, ...] = (
    1713,
    1715,
    1716,
    1735,
    1696,
    1694,
    1657,
    3543,
    2774,
    2811,
    2813,
    2850,
    2833,
    2832,
    2830,
)
LIP_OUTSIDE_RING_LOWER_VIDS: tuple[int, ...] = (
    1576,
    1577,
    1773,
    1774,
    1795,
    1802,
    1865,
    3503,
    2948,
    2905,
    2898,
    2881,
    2880,
    2713,
    2712,
)
LIP_INSIDE_RING_UPPER_VIDS: tuple[int, ...] = (
    1595,
    1746,
    1747,
    1742,
    1739,
    1665,
    1666,
    3514,
    2783,
    2782,
    2854,
    2857,
    2862,
    2861,
    2731,
)
LIP_INSIDE_RING_LOWER_VIDS: tuple[int, ...] = (
    1572,
    1573,
    1860,
    1862,
    1830,
    1835,
    1852,
    3497,
    2941,
    2933,
    2930,
    2945,
    2943,
    2709,
    2708,
)
LEFT_IRIS_CENTER_RING_VIDS: tuple[int, ...] = (
    3931,
    3935,
    3939,
    3943,
    3947,
    3951,
    3955,
    3959,
    3963,
    3967,
    3971,
    3975,
    3979,
    3983,
    3987,
    3991,
    3995,
    3999,
    4003,
    4007,
    4011,
    4015,
    4019,
    4023,
    4027,
    4031,
    4035,
    4039,
    4043,
    4047,
    4051,
    4056,
)
RIGHT_IRIS_CENTER_RING_VIDS: tuple[int, ...] = (
    4477,
    4481,
    4485,
    4489,
    4493,
    4497,
    4501,
    4505,
    4509,
    4513,
    4517,
    4521,
    4525,
    4529,
    4533,
    4537,
    4541,
    4545,
    4549,
    4553,
    4557,
    4561,
    4565,
    4569,
    4573,
    4577,
    4581,
    4585,
    4589,
    4593,
    4597,
    4602,
)


@dataclass(frozen=True, slots=True)
class FlameSemanticTopology:
    """Universal triangle and vertex semantic masks for FLAME-2023 + procedural teeth."""

    left_eyeball_faces: NDArray[np.bool_]
    right_eyeball_faces: NDArray[np.bool_]
    eyeball_faces: NDArray[np.bool_]
    left_iris_faces: NDArray[np.bool_]
    right_iris_faces: NDArray[np.bool_]
    iris_faces: NDArray[np.bool_]
    sclera_faces: NDArray[np.bool_]
    eyelid_faces: NDArray[np.bool_]
    lips_tight_faces: NDArray[np.bool_]
    inner_mouth_faces: NDArray[np.bool_]
    upper_teeth_faces: NDArray[np.bool_]
    lower_teeth_faces: NDArray[np.bool_]
    teeth_faces: NDArray[np.bool_]
    upper_teeth_labial_faces: NDArray[np.bool_]
    lower_teeth_labial_faces: NDArray[np.bool_]
    teeth_labial_faces: NDArray[np.bool_]
    exterior_skin_faces: NDArray[np.bool_]
    aperture_faces: NDArray[np.bool_]


def _sample_uv_mask_on_faces(
    mask_2d: NDArray[np.bool_],
    face_uv_centroids: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Evaluate a ``(H, W)`` FLAME UV boolean mask at ``(F_base, 2)`` face UV centroids."""
    height, width = mask_2d.shape
    px = np.clip(np.rint(face_uv_centroids[:, 0] * float(width - 1)).astype(np.int32), 0, width - 1)
    py = np.clip(
        np.rint((1.0 - face_uv_centroids[:, 1]) * float(height - 1)).astype(np.int32),
        0,
        height - 1,
    )
    return cast(NDArray[np.bool_], mask_2d[py, px].astype(np.bool_))


@lru_cache(maxsize=4)
def _load_cached_topology(assets_dir_str: str) -> FlameSemanticTopology:
    """Parse ``head_template_mesh.obj`` + ``uv_masks.npz`` once and cache semantic masks."""
    assets_dir = Path(assets_dir_str)
    obj_path = assets_dir / "head_template_mesh.obj"
    uvm_path = assets_dir / "uv_masks.npz"
    if not obj_path.is_file() or not uvm_path.is_file():
        msg = f"Missing static FLAME topology files under {assets_dir}"
        raise FileNotFoundError(msg)

    vts: list[list[float]] = []
    fts: list[list[int]] = []
    for raw_line in obj_path.read_text(encoding="utf-8").splitlines():
        if raw_line.startswith("vt "):
            parts = raw_line.split()
            vts.append([float(parts[1]), float(parts[2])])
        elif raw_line.startswith("f "):
            parts = raw_line.split()[1:4]
            fts.append([int(p.split("/")[1]) - 1 for p in parts])

    vt_arr = np.asarray(vts, dtype=np.float64)
    ft_arr = np.asarray(fts, dtype=np.int32)
    if len(ft_arr) != BASE_FLAME_NUM_FACES:
        msg = f"Expected {BASE_FLAME_NUM_FACES} base faces in {obj_path}, got {len(ft_arr)}"
        raise ValueError(msg)

    face_uv_c = vt_arr[ft_arr].mean(axis=1)
    total_faces = int(FlameTopologyConst.NUM_FACES)

    def _pad_base_mask(base_bool: NDArray[np.bool_]) -> NDArray[np.bool_]:
        out = np.zeros(total_faces, dtype=np.bool_)
        out[:BASE_FLAME_NUM_FACES] = base_bool
        return out

    with np.load(uvm_path) as uvm:
        left_eb = _pad_base_mask(_sample_uv_mask_on_faces(uvm["left_eyeball"], face_uv_c))
        right_eb = _pad_base_mask(_sample_uv_mask_on_faces(uvm["right_eyeball"], face_uv_c))
        eyeballs = left_eb | right_eb
        left_ir = _pad_base_mask(_sample_uv_mask_on_faces(uvm["left_iris"], face_uv_c)) & left_eb
        right_ir = _pad_base_mask(_sample_uv_mask_on_faces(uvm["right_iris"], face_uv_c)) & right_eb
        irises = left_ir | right_ir
        sclerae = eyeballs & (~irises)
        eyelids = _pad_base_mask(_sample_uv_mask_on_faces(uvm["eyelids"], face_uv_c)) & (~eyeballs)
        lips_tight = _pad_base_mask(_sample_uv_mask_on_faces(uvm["lips_tight"], face_uv_c)) & (
            ~eyeballs
        )
        inner_mouth = _pad_base_mask(_sample_uv_mask_on_faces(uvm["lip_inside"], face_uv_c)) & (
            ~eyeballs
        )

    upper_teeth = np.zeros(total_faces, dtype=np.bool_)
    upper_teeth[UPPER_TEETH_FACE_START:UPPER_TEETH_FACE_END] = True
    lower_teeth = np.zeros(total_faces, dtype=np.bool_)
    lower_teeth[LOWER_TEETH_FACE_START:LOWER_TEETH_FACE_END] = True
    teeth = upper_teeth | lower_teeth

    upper_labial = np.zeros(total_faces, dtype=np.bool_)
    upper_labial[UPPER_TEETH_FACE_START:UPPER_TEETH_LABIAL_END] = True
    lower_labial = np.zeros(total_faces, dtype=np.bool_)
    lower_labial[LOWER_TEETH_FACE_START:LOWER_TEETH_LABIAL_END] = True
    teeth_labial = upper_labial | lower_labial

    exterior_skin = (~eyeballs) & (~inner_mouth) & (~teeth)
    aperture = eyeballs | eyelids | lips_tight | inner_mouth | teeth

    return FlameSemanticTopology(
        left_eyeball_faces=left_eb,
        right_eyeball_faces=right_eb,
        eyeball_faces=eyeballs,
        left_iris_faces=left_ir,
        right_iris_faces=right_ir,
        iris_faces=irises,
        sclera_faces=sclerae,
        eyelid_faces=eyelids,
        lips_tight_faces=lips_tight,
        inner_mouth_faces=inner_mouth,
        upper_teeth_faces=upper_teeth,
        lower_teeth_faces=lower_teeth,
        teeth_faces=teeth,
        upper_teeth_labial_faces=upper_labial,
        lower_teeth_labial_faces=lower_labial,
        teeth_labial_faces=teeth_labial,
        exterior_skin_faces=exterior_skin,
        aperture_faces=aperture,
    )


def load_flame_semantic_topology(
    flame_assets_dir: Path | None = None,
) -> FlameSemanticTopology:
    """Load universal FLAME-2023 + teeth semantic triangle masks from ``assets/flame``."""
    target_dir = (flame_assets_dir or FLAME_ASSETS_DIR).resolve()
    return _load_cached_topology(str(target_dir))


def build_fallback_topology_from_lbs(
    faces: NDArray[np.int32],
    lbs_weights: NDArray[np.float64],
) -> FlameSemanticTopology:
    """Construct topological masks from LBS weights on synthetic toy unit-test meshes."""
    nf = len(faces)
    left_eb = cast(NDArray[np.bool_], lbs_weights[faces, 3].mean(axis=1) > 0.40)
    right_eb = cast(NDArray[np.bool_], lbs_weights[faces, 4].mean(axis=1) > 0.40)
    eyeballs = left_eb | right_eb
    empty = np.zeros(nf, dtype=np.bool_)
    is_teeth = cast(NDArray[np.bool_], (faces >= BASE_FLAME_NUM_VERTS).any(axis=1))
    jaw_w = lbs_weights[faces, 2].mean(axis=1)
    upper_teeth = is_teeth & (jaw_w < 0.5)
    lower_teeth = is_teeth & (jaw_w >= 0.5)
    exterior_skin = (~eyeballs) & (~is_teeth)
    return FlameSemanticTopology(
        left_eyeball_faces=left_eb,
        right_eyeball_faces=right_eb,
        eyeball_faces=eyeballs,
        left_iris_faces=empty.copy(),
        right_iris_faces=empty.copy(),
        iris_faces=empty.copy(),
        sclera_faces=eyeballs.copy(),
        eyelid_faces=empty.copy(),
        lips_tight_faces=empty.copy(),
        inner_mouth_faces=empty.copy(),
        upper_teeth_faces=upper_teeth,
        lower_teeth_faces=lower_teeth,
        teeth_faces=is_teeth,
        upper_teeth_labial_faces=upper_teeth.copy(),
        lower_teeth_labial_faces=lower_teeth.copy(),
        teeth_labial_faces=is_teeth.copy(),
        exterior_skin_faces=exterior_skin,
        aperture_faces=eyeballs | is_teeth,
    )


def resolve_topology_for_mesh(
    faces: NDArray[np.int32],
    lbs_weights: NDArray[np.float64],
    flame_assets_dir: Path | None = None,
) -> FlameSemanticTopology:
    """Return exact FLAME UV-mask topology for real FLAME meshes, or LBS fallback for toy tests."""
    if len(faces) == int(FlameTopologyConst.NUM_FACES) and len(lbs_weights) >= BASE_FLAME_NUM_VERTS:
        try:
            topo = load_flame_semantic_topology(flame_assets_dir)
            # Verify face vertex indices match real FLAME (eyeball faces have high J3/J4 weight)
            eb_lbs = float(
                (
                    lbs_weights[faces[topo.eyeball_faces], 3]
                    + lbs_weights[faces[topo.eyeball_faces], 4]
                ).mean()
            )
            if eb_lbs > 0.65:
                return topo
        except FileNotFoundError:
            pass
    return build_fallback_topology_from_lbs(faces, lbs_weights)


def solve_eyeball_rotation_rotvec(
    canonical_iris_dir: NDArray[np.float64],
    target_gaze_dir: NDArray[np.float64],
    max_angle_rad: float = 0.42,
) -> NDArray[np.float32]:
    """Compute shortest-arc twist-free SO(3) axis-angle vector rotating ``canonical`` -> ``target``.

    Args:
        canonical_iris_dir: Unit 3D vector from eyeball joint center to canonical iris center.
        target_gaze_dir: Unit 3D vector from eyeball joint center to observed iris center.
        max_angle_rad: Safety physiological clamp (~24 deg) preventing degenerate outlier flips.

    Returns:
        ``(3,)`` float32 axis-angle rotation vector for FLAME ``eyes_pose`` slice.
    """
    d_can: NDArray[np.float64] = np.asarray(canonical_iris_dir, dtype=np.float64).reshape(-1)
    d_tgt: NDArray[np.float64] = np.asarray(target_gaze_dir, dtype=np.float64).reshape(-1)
    n_can = float(np.linalg.norm(d_can))
    n_tgt = float(np.linalg.norm(d_tgt))
    if n_can < 1e-8 or n_tgt < 1e-8:
        return np.zeros(3, dtype=np.float32)
    d_can = d_can / n_can
    d_tgt = d_tgt / n_tgt

    axis = np.cross(d_can, d_tgt)
    sin_theta = float(np.linalg.norm(axis))
    cos_theta = float(np.clip(np.dot(d_can, d_tgt), -1.0, 1.0))
    if sin_theta < 1e-7:
        return np.zeros(3, dtype=np.float32)
    angle = min(float(np.arctan2(sin_theta, cos_theta)), float(max_angle_rad))
    rotvec = (axis / sin_theta) * angle
    return rotvec.astype(np.float32)
