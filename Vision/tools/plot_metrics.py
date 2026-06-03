import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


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


def resolve_scalars_path(path_like: str) -> Path:
    """Resolve scalars path from file, vis_data dir, or work_dir recursively."""
    p = Path(path_like)

    if p.is_file() and p.name == "scalars.json":
        return p

    if p.is_dir():
        direct = p / "scalars.json"
        if direct.exists():
            return direct
        candidates = sorted(p.glob("**/vis_data/scalars.json"), key=lambda x: x.stat().st_mtime, reverse=True)
        if candidates:
            return candidates[0]

    if not p.exists():
        candidates = sorted(Path(".").glob("**/vis_data/scalars.json"), key=lambda x: x.stat().st_mtime, reverse=True)
        if candidates:
            return candidates[0]

    raise FileNotFoundError(f"Cannot find scalars file: {p}")


def pick_series(rows: List[Dict], key: str) -> (List[float], List[float]):
    xs: List[float] = []
    ys: List[float] = []
    for r in rows:
        if key in r:
            x = r.get("step", r.get("iter", r.get("epoch", len(xs))))
            xs.append(float(x))
            ys.append(float(r[key]))
    return xs, ys


def plot_curve(xs: List[float], ys: List[float], title: str, ylabel: str, out_path: Path) -> None:
    if not xs or not ys:
        return
    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, linewidth=2)
    plt.title(title)
    plt.xlabel("Step")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot MMDetection training curves from scalars.json")
    parser.add_argument(
        "--scalars",
        default="work_dirs/rtmdet_tiny_coco_student/vis_data/scalars.json",
        help="Path to MMDetection scalars.json",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/figures",
        help="Output directory for figures",
    )
    args = parser.parse_args()

    scalars_path = resolve_scalars_path(args.scalars)
    print(f"[INFO] Using scalars: {scalars_path}")

    rows = load_scalars(scalars_path)
    out_dir = Path(args.out_dir)

    loss_candidates = ["loss", "loss_cls", "loss_bbox"]
    for key in loss_candidates:
        xs, ys = pick_series(rows, key)
        if xs:
            plot_curve(xs, ys, f"Training {key}", key, out_dir / f"{key}_curve.png")

    map_candidates = [
        "egohands/bbox_mAP",
        "egohands/bbox_mAP_50",
        "coco/bbox_mAP",
        "bbox_mAP",
        "coco/bbox_mAP_50",
    ]
    for key in map_candidates:
        xs, ys = pick_series(rows, key)
        if xs:
            safe = key.replace("/", "_")
            plot_curve(xs, ys, f"Validation {key}", key, out_dir / f"{safe}_curve.png")

    print(f"[INFO] Figures saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
