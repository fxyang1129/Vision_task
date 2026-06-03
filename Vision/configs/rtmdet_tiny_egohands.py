"""RTMDet-tiny config for EgoHands hand detection (CPU friendly)."""

_base_ = "../demonstration_handdetection/mmdet_weights/rtmdet_tiny_8xb32-300e_coco.py"

classes = ("hand",)
metainfo = dict(classes=classes)

data_root = "data/egohands/"

model = dict(
    bbox_head=dict(num_classes=1),
)

# Use pretrained COCO weights to speed up convergence on CPU.
load_from = "./demonstration_handdetection/mmdet_weights/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth"

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        metainfo=metainfo,
        ann_file="annotations/instances_train.json",
        data_prefix=dict(img=""),
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        metainfo=metainfo,
        ann_file="annotations/instances_val.json",
        data_prefix=dict(img=""),
        test_mode=True,
    ),
)

# Keep test aligned with val.
test_dataloader = val_dataloader

val_evaluator = dict(
    type="CocoMetric",
    ann_file=data_root + "annotations/instances_val.json",
    metric="bbox",
    prefix="egohands",
)

test_evaluator = val_evaluator

# CPU budget target: around 4-5 hours on common laptop CPU.
max_epochs = 12
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=1)

default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=3, save_best="egohands/bbox_mAP"),
    logger=dict(type="LoggerHook", interval=20),
)

work_dir = "./work_dirs/rtmdet_tiny_egohands"
