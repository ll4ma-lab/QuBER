# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.data import MetadataCatalog

# The dataset registration module (`datasets`) was not released with this repo.
# Register only the metadata needed at inference time: a single class-agnostic "object" category.
for _name in ("uoais_sim_train_panoptic", "uoais_sim_val_panoptic"):
    MetadataCatalog.get(_name).set(
        thing_classes=["object"],
        thing_dataset_id_to_contiguous_id={1: 0},
        label_divisor=1000,
        ignore_label=255,
    )
