import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT_REAL = Path(__file__).resolve().parents[1]
PROJECT_ROOT_ALIAS = Path(r"E:\RedBook")
PROJECT_ROOT = PROJECT_ROOT_ALIAS if PROJECT_ROOT_ALIAS.exists() else PROJECT_ROOT_REAL


def resolve_path(path_str: str, base_dir: Path = PROJECT_ROOT) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return base_dir / path


def validate_egohands_root(data_root: Path) -> None:
    required = [
        data_root / "annotations" / "instances_train.json",
        data_root / "annotations" / "instances_val.json",
    ]
    missing = [p for p in required if not p.exists()]
    if not missing:
        return

    lines = ["[ERROR] EgoHands dataset is incomplete. Missing paths:"]
    lines.extend([f"  - {p}" for p in missing])
    lines.append("[HINT] Prepare EgoHands first:")
    lines.append("  python tools/prepare_egohands.py --data-root data/egohands")
    raise FileNotFoundError("\n".join(lines))


def create_coco_subset_annotation(src_ann: Path, dst_ann: Path, max_images: int) -> Path:
    if max_images <= 0:
        return src_ann

    if dst_ann.exists():
        try:
            with dst_ann.open("r", encoding="utf-8") as f:
                cached = json.load(f)
            if len(cached.get("images", [])) <= max_images:
                return dst_ann
        except Exception:
            pass

    with src_ann.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    images = sorted(coco.get("images", []), key=lambda item: item.get("id", 0))[:max_images]
    keep_image_ids = {image["id"] for image in images}
    annotations = [ann for ann in coco.get("annotations", []) if ann.get("image_id") in keep_image_ids]

    subset = dict(coco)
    subset["images"] = images
    subset["annotations"] = annotations
    subset["info"] = coco.get("info", {})
    subset["licenses"] = coco.get("licenses", [])

    dst_ann.parent.mkdir(parents=True, exist_ok=True)
    with dst_ann.open("w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False)

    return dst_ann


def find_mmdet_train_script() -> Path:
    try:
        import mmdet  # type: ignore
    except Exception as exc:
        raise RuntimeError("MMDetection is not installed in current environment") from exc

    pkg_dir = Path(mmdet.__file__).resolve().parent
    train_script = pkg_dir / ".mim" / "tools" / "train.py"
    if not train_script.exists():
        raise FileNotFoundError(f"Cannot find train.py at {train_script}")
    return train_script


def main() -> int:
    parser = argparse.ArgumentParser(description="Train RTMDet on EgoHands (CPU friendly)")
    parser.add_argument("--config", default="configs/rtmdet_tiny_egohands.py", help="MMDetection config path")
    parser.add_argument("--work-dir", default="work_dirs/rtmdet_tiny_egohands", help="Work directory")
    parser.add_argument("--data-root", default="data/egohands", help="EgoHands root")
    parser.add_argument("--max-epochs", type=int, default=12, help="Total epochs")
    parser.add_argument("--val-interval", type=int, default=1, help="Validation interval")
    parser.add_argument("--batch-size", type=int, default=2, help="Train batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--train-samples", type=int, default=0, help="Use only the first N train images; 0 means full train set")
    parser.add_argument("--val-samples", type=int, default=0, help="Use only the first N val images; 0 means full val set")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--launcher", default="none", choices=["none", "pytorch"], help="Distributed launcher")
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    work_dir = resolve_path(args.work_dir)
    data_root = resolve_path(args.data_root)

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    validate_egohands_root(data_root)
    data_root_norm = str(data_root).replace("\\", "/").rstrip("/") + "/"

    subset_dir = work_dir / "subset_annotations"
    train_ann = data_root / "annotations" / "instances_train.json"
    val_ann = data_root / "annotations" / "instances_val.json"
    train_ann_use = train_ann
    val_ann_use = val_ann

    if args.train_samples > 0:
        train_ann_use = create_coco_subset_annotation(
            train_ann,
            subset_dir / f"instances_train_subset{args.train_samples}.json",
            args.train_samples,
        )

    if args.val_samples > 0:
        val_ann_use = create_coco_subset_annotation(
            val_ann,
            subset_dir / f"instances_val_subset{args.val_samples}.json",
            args.val_samples,
        )

    train_ann_use_str = str(train_ann_use).replace("\\", "/")
    val_ann_use_str = str(val_ann_use).replace("\\", "/")

    cfg_options = [
        f"data_root={data_root_norm}",
        f"train_dataloader.dataset.data_root={data_root_norm}",
        f"val_dataloader.dataset.data_root={data_root_norm}",
        f"test_dataloader.dataset.data_root={data_root_norm}",
        f"train_dataloader.dataset.ann_file={train_ann_use_str}",
        f"val_dataloader.dataset.ann_file={val_ann_use_str}",
        f"test_dataloader.dataset.ann_file={val_ann_use_str}",
        f"val_evaluator.ann_file={val_ann_use_str}",
        f"test_evaluator.ann_file={val_ann_use_str}",
        f"max_epochs={args.max_epochs}",
        f"train_cfg.max_epochs={args.max_epochs}",
        f"train_cfg.val_interval={args.val_interval}",
        f"train_dataloader.batch_size={args.batch_size}",
        f"train_dataloader.num_workers={args.num_workers}",
        f"val_dataloader.num_workers={args.num_workers}",
        f"test_dataloader.num_workers={args.num_workers}",
        f"train_dataloader.persistent_workers={str(args.num_workers > 0)}",
        f"val_dataloader.persistent_workers={str(args.num_workers > 0)}",
        f"test_dataloader.persistent_workers={str(args.num_workers > 0)}",
    ]

    train_script = find_mmdet_train_script()
    cmd = [
        sys.executable,
        str(train_script),
        str(config_path),
        "--work-dir",
        str(work_dir),
        "--launcher",
        args.launcher,
        "--cfg-options",
        *cfg_options,
    ]

    if args.resume:
        cmd.append("--resume")

    os.makedirs(work_dir, exist_ok=True)
    print("[INFO] Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
