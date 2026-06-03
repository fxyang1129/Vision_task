import argparse
import subprocess
import sys
from pathlib import Path


def validate_coco_root(data_root: Path) -> None:
    required = [
        data_root / "annotations" / "instances_val2017.json",
        data_root / "val2017",
    ]
    missing = [p for p in required if not p.exists()]
    if not missing:
        return

    lines = ["[ERROR] COCO evaluation paths are incomplete. Missing paths:"]
    lines.extend([f"  - {p}" for p in missing])
    lines.append("[HINT] Expected layout:")
    lines.append("  data/coco/")
    lines.append("    annotations/instances_val2017.json")
    lines.append("    val2017/")
    lines.append("[HINT] Auto-prepare on Windows:")
    lines.append("  powershell -ExecutionPolicy Bypass -File tools/prepare_coco.ps1 -DataRoot data/coco -Mode full")
    raise FileNotFoundError("\n".join(lines))


def find_mmdet_test_script() -> Path:
    try:
        import mmdet  # type: ignore
    except Exception as exc:
        raise RuntimeError("MMDetection is not installed in current environment") from exc

    pkg_dir = Path(mmdet.__file__).resolve().parent
    test_script = pkg_dir / ".mim" / "tools" / "test.py"
    if not test_script.exists():
        raise FileNotFoundError(f"Cannot find test.py at {test_script}")
    return test_script


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RTMDet on COCO test/val set")
    parser.add_argument(
        "--config",
        default="configs/rtmdet_tiny_coco_student.py",
        help="Path to MMDetection config",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint file to evaluate",
    )
    parser.add_argument(
        "--data-root",
        default="data/coco",
        help="COCO root directory (contains annotations/, val2017/)",
    )
    parser.add_argument("--launcher", default="none", choices=["none", "pytorch"], help="Distributed launcher")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    validate_coco_root(data_root)
    data_root_norm = data_root.as_posix().rstrip("/") + "/"

    test_script = find_mmdet_test_script()
    cmd = [
        sys.executable,
        str(test_script),
        args.config,
        args.checkpoint,
        "--launcher",
        args.launcher,
        "--cfg-options",
        f"data_root={data_root_norm}",
        f"val_dataloader.dataset.data_root={data_root_norm}",
        f"test_dataloader.dataset.data_root={data_root_norm}",
        f"val_evaluator.ann_file={data_root_norm}annotations/instances_val2017.json",
        f"test_evaluator.ann_file={data_root_norm}annotations/instances_val2017.json",
    ]

    print("[INFO] Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
