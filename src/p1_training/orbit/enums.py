"""Enumeration definitions for static 360-degree orbit reconstruction (Stages A-F0)."""

from __future__ import annotations

from enum import IntEnum

from p1_training.enums import StrEnum


class OrbitRingType(StrEnum):
    """Canonical orbit ring types in the three-ring hemispherical capture protocol."""

    EYE_LEVEL = "EYE_LEVEL_ORBIT"
    OVERHEAD = "OVERHEAD_ORBIT"
    LOW_ANGLE = "LOW_ANGLE_ORBIT"


class TakeIdentifier(StrEnum):
    """Standard take directory identifiers in samples/appearance_orbit."""

    TAKE_0001 = "take_0001"
    TAKE_0002 = "take_0002"
    TAKE_0003 = "take_0003"


class CameraModelType(StrEnum):
    """Supported COLMAP camera intrinsic models."""

    PINHOLE = "PINHOLE"
    SIMPLE_PINHOLE = "SIMPLE_PINHOLE"
    OPENCV = "OPENCV"


class BrushAlphaMode(StrEnum):
    """Alpha channel supervision modes supported by OOOBrush."""

    TRANSPARENT = "transparent"
    MASKED = "masked"


class MattingBackendType(StrEnum):
    """Foreground portrait segmentation and alpha matting backends."""

    APPLE_VISION_GUIDED = "apple_vision_guided"
    RVM_TORCHSCRIPT = "rvm_torchscript"
    GRABCUT_FALLBACK = "grabcut_fallback"


class PoseValidationStatus(StrEnum):
    """Validation outcome of COLMAP Bundle Adjustment and photometric/reprojection checks."""

    VALIDATED = "validated"
    FALLBACK_TO_PRIOR = "fallback_to_prior"
    REJECTED = "rejected"


class SphericalHarmonicsDegree(IntEnum):
    """Spherical Harmonics degree for view-dependent Gaussian radiance."""

    DEGREE_0 = 0
    DEGREE_1 = 1
    DEGREE_2 = 2
    DEGREE_3 = 3


class FacialLandmarkRegion(StrEnum):
    """Apple Vision 2D facial landmark region keys used for 58-point head lock and blink check."""

    LEFT_EYEBROW = "leftEyebrow"
    RIGHT_EYEBROW = "rightEyebrow"
    LEFT_EYE = "leftEye"
    RIGHT_EYE = "rightEye"
    NOSE_CREST = "noseCrest"
    NOSE = "nose"
    OUTER_LIPS = "outerLips"
    INNER_LIPS = "innerLips"
