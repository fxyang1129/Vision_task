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


def path_for_mmengine(path: Path) -> str:
    """Return a path string suitable for MMEngine."""
    return str(path)


def validate_coco_root(data_root: Path) -> None:
    required = [
        data_root / "annotations" / "instances_train2017.json",
        data_root / "annotations" / "instances_val2017.json",
        data_root / "train2017",
        data_root / "val2017",
    ]
    missing = [p for p in required if not p.exists()]
    if not missing:
        return

    lines = ["[ERROR] COCO dataset is incomplete. Missing paths:"]
    lines.extend([f"  - {p}" for p in missing])
    lines.append("[HINT] Expected layout:")
    lines.append("  data/coco/")
    lines.append("    annotations/instances_train2017.json")
    lines.append("    annotations/instances_val2017.json")
    lines.append("    train2017/")
    lines.append("    val2017/")
    lines.append("[HINT] Auto-prepare on Windows:")
    lines.append("  powershell -ExecutionPolicy Bypass -File tools/prepare_coco.ps1 -DataRoot data/coco -Mode full")
    raise FileNotFoundError("\n".join(lines))


def create_coco_subset_annotation(src_ann: Path, dst_ann: Path, max_images: int) -> Path:
    """Create a smaller COCO annotation file that keeps the first max_images images."""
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
    parser = argparse.ArgumentParser(description="Train RTMDet on COCO (assignment pipeline)")
    parser.add_argument(
        "--config",
        default="configs/rtmdet_tiny_coco_student.py",
        help="Path to MMDetection config",
    )
    parser.add_argument(
        "--work-dir",
        default="work_dirs/rtmdet_tiny_coco_student",
        help="Work directory for logs/checkpoints",
    )
    parser.add_argument(
        "--data-root",
        default="data/coco",
        help="COCO root directory (contains annotations/, train2017/, val2017/)",
    )
    parser.add_argument("--max-epochs", type=int, default=50, help="Total training epochs")
    parser.add_argument("--val-interval", type=int, default=5, help="Validation interval in epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Train batch size (CPU建议 2~4)")
    parser.add_argument("--num-workers", type=int, default=2, help="Dataloader workers (Windows/CPU建议 0~2)")
    parser.add_argument("--train-samples", type=int, default=0, help="Use only the first N train images; 0 means full train set")
    parser.add_argument("--val-samples", type=int, default=0, help="Use only the first N val images; 0 means full val set")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision")
    parser.add_argument("--launcher", default="none", choices=["none", "pytorch"], help="Distributed launcher")
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    work_dir = resolve_path(args.work_dir)
    data_root = resolve_path(args.data_root)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    validate_coco_root(data_root)
    data_root_norm = path_for_mmengine(data_root).rstrip("/") + "/"
    config_path_str = path_for_mmengine(config_path)
    work_dir_str = path_for_mmengine(work_dir)

    subset_dir = work_dir / "subset_annotations"
    train_ann = data_root / "annotations" / "instances_train2017.json"
    val_ann = data_root / "annotations" / "instances_val2017.json"
    train_ann_use = train_ann
    val_ann_use = val_ann

    if args.train_samples > 0:
        train_ann_use = create_coco_subset_annotation(
            train_ann,
            subset_dir / f"instances_train2017_subset{args.train_samples}.json",
            args.train_samples,
        )

    if args.val_samples > 0:
        val_ann_use = create_coco_subset_annotation(
            val_ann,
            subset_dir / f"instances_val2017_subset{args.val_samples}.json",
            args.val_samples,
        )

    cfg_options = [
        f"data_root={data_root_norm}",
        f"train_dataloader.dataset.data_root={data_root_norm}",
        f"val_dataloader.dataset.data_root={data_root_norm}",
        f"test_dataloader.dataset.data_root={data_root_norm}",
        f"train_dataloader.dataset.ann_file={path_for_mmengine(train_ann_use)}",
        f"val_dataloader.dataset.ann_file={path_for_mmengine(val_ann_use)}",
        f"test_dataloader.dataset.ann_file={path_for_mmengine(val_ann_use)}",
        f"val_evaluator.ann_file={path_for_mmengine(val_ann_use)}",
        f"test_evaluator.ann_file={path_for_mmengine(val_ann_use)}",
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
        config_path_str,
        "--work-dir",
        work_dir_str,
        "--launcher",
        args.launcher,
        "--cfg-options",
        *cfg_options,
    ]

    if args.resume:
        cmd.append("--resume")

    if args.amp:
        cmd.extend(["--amp"])

    os.makedirs(work_dir, exist_ok=True)

    print("[INFO] Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
