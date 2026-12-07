# Copyright (c) Facebook, Inc. and its affiliates.
"""QuBER: quadruple boundary error refinement for unseen object instance segmentation.

Importing this package registers the dataset metadata and the QuBER model components
with detectron2. Training-only components (dataset mappers, test-time augmentation,
evaluator) are imported lazily on first access so that inference does not need the
training dependencies (panopticapi, pyfastnoisesimd, pycocotools).
"""
import importlib
from pathlib import Path

from . import data  # registers dataset metadata
from . import modeling  # registers the QuBER meta-architecture, heads and backbone
from .config import add_maskformer2_config, add_mask_refiner_config, add_panoptic_deeplab_config

_LAZY_ATTRS = {
    "COCOInstanceNewBaselineDatasetMapper": ".data.dataset_mappers.coco_instance_new_baseline_dataset_mapper",
    "COCOPanopticNewBaselineDatasetMapper": ".data.dataset_mappers.coco_panoptic_new_baseline_dataset_mapper",
    "MaskFormerInstanceDatasetMapper": ".data.dataset_mappers.mask_former_instance_dataset_mapper",
    "MaskFormerPanopticDatasetMapper": ".data.dataset_mappers.mask_former_panoptic_dataset_mapper",
    "MaskFormerSemanticDatasetMapper": ".data.dataset_mappers.mask_former_semantic_dataset_mapper",
    "PerturbedInstanceDatasetMapper": ".data.dataset_mappers.perturbed_instance_dataset_mapper",
    "PerturbedPanopticDatasetMapper": ".data.dataset_mappers.perturbed_panoptic_dataset_mapper",
    "SemanticSegmentorWithTTA": ".test_time_augmentation",
    "InstanceSegEvaluator": ".evaluation.instance_evaluation",
}


def __getattr__(name):
    if name in _LAZY_ATTRS:
        module = importlib.import_module(_LAZY_ATTRS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def default_config_path() -> Path:
    """Path of the inference config that matches the released QuBER checkpoint."""
    return Path(__file__).resolve().parent / "configs" / "quber.yaml"
