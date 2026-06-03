"""Student reproducible config for COCO object detection.

Base: official RTMDet-tiny COCO config from MMDetection.
This file keeps algorithm consistency while exposing practical settings
for coursework training/evaluation.
"""

_base_ = "../demonstration_handdetection/mmdet_weights/rtmdet_tiny_8xb32-300e_coco.py"

# Keep a dedicated work directory for this assignment.
work_dir = "./work_dirs/rtmdet_tiny_coco_student"

# Faster training for coursework iteration (can be increased).
max_epochs = 50
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=5)

# Save checkpoints more frequently for report ablations.
default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=5, max_keep_ckpts=5),
    logger=dict(type="LoggerHook", interval=50),
)

# Standard COCO metrics.
val_evaluator = dict(type="CocoMetric", metric="bbox")
test_evaluator = dict(type="CocoMetric", metric="bbox")
