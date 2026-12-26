"""Static 360-degree 3-ring orbit reconstruction & FLAME canonical alignment (Stages A-F0).

Reconstructs a subject's 360-degree static appearance shell (``avatar_360.ply`` + COLMAP BA
``dataset_207_colmap/`` + ``face_rois.json`` + canonical ``flame_param/00000.npz`` +
``transforms_train.json``) directly from raw iPhone three-ring orbit captures, feeding into
``p1_training.merge`` and dynamic FLAME-bound GaussianAvatars training.
"""

from p1_training.orbit.pipeline import (
    default_orbit_paths,
    run_orbit_reconstruction_pipeline,
)

__all__ = [
    "default_orbit_paths",
    "run_orbit_reconstruction_pipeline",
]
