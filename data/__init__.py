"""Dataset utilities and augmentation pipelines for Clash AI."""

from __future__ import annotations

__all__ = [
    "augment_npz_dataset",
    "compute_wait_play_class_weights",
    "mirror_global_vector_lr",
    "mirror_sample_lr",
    "mirror_spatial_grid_lr",
    "mirror_tile_mask_lr",
    "mirror_zone_index_lr",
    "mirror_zone_xy_lr",
    "verify_flip_symmetry",
]


def __getattr__(name: str):
    if name in __all__:
        from data import augment

        return getattr(augment, name)
    raise AttributeError(f"module 'data' has no attribute {name!r}")
