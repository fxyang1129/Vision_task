import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


def load_scalars(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def best_of_key(rows: List[Dict], key: str) -> Tuple[float, Dict]:
    best_val = float("-inf")
    best_row: Dict = {}
    for r in rows:
        if key in r:
            v = float(r[key])
            if v > best_val:
                best_val = v
                best_row = r
    return best_val, best_row


def choose_metric_prefix(rows: List[Dict]) -> str:
    prefixes = ("egohands", "coco", "")
    keys = ["bbox_mAP", "bbox_mAP_50", "bbox_mAP_75", "bbox_mAP_s", "bbox_mAP_m", "bbox_mAP_l"]
    for prefix in prefixes:
        probe = f"{prefix}/{keys[0]}" if prefix else keys[0]
        if any(probe in r for r in rows):
            return prefix
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract best COCO metrics from MMDetection scalars.json")
    parser.add_argument(
        "--scalars",
        default="work_dirs/rtmdet_tiny_coco_student/vis_data/scalars.json",
        help="Path to scalars.json",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Metric prefix to use, e.g. egohands or coco. Empty means auto-detect.",
    )
    args = parser.parse_args()

    path = Path(args.scalars)
    if not path.exists():
        raise FileNotFoundError(f"Cannot find {path}")

    rows = load_scalars(path)
    prefix = args.prefix.strip()
    if not prefix:
        prefix = choose_metric_prefix(rows)
    keys = ["bbox_mAP", "bbox_mAP_50", "bbox_mAP_75", "bbox_mAP_s", "bbox_mAP_m", "bbox_mAP_l"]

    print(f"Best validation metrics (prefix={prefix or 'none'}):")
    for k in keys:
        metric_key = f"{prefix}/{k}" if prefix else k
        v, row = best_of_key(rows, metric_key)
        if v == float("-inf"):
            continue
        epoch = row.get("epoch", "N/A")
        step = row.get("step", row.get("iter", "N/A"))
        print(f"- {metric_key}: {v:.4f} (epoch={epoch}, step={step})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
