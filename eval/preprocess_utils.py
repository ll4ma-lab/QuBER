"""Backward-compatible shim: the preprocessing helpers now live in ``quber.preprocess_utils``."""
from quber.preprocess_utils import (  # noqa: F401
    array_to_tensor,
    build_matrix_of_indices,
    compute_xyz,
    inpaint_depth,
    normalize_depth,
    standardize_image,
    unnormalize_depth,
)
