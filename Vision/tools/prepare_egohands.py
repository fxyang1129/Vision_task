import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from urllib.request import urlretrieve

from PIL import Image


DOWNLOAD_URLS = [
    "https://github.com/haotian-liu/egohands_data/archive/refs/heads/master.zip",
    "https://vision.soic.indiana.edu/egohands_files/egohands_data.zip",
]

HAND_FIELDS = ("myleft", "myright", "yourleft", "yourright")


def is_valid_zip(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    return zipfile.is_zipfile(path)


def try_loadmat(path: Path):
    try:
        from scipy.io import loadmat  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "scipy is required to parse polygons.mat. "
            "Install with: pip install -i https://pypi.tuna.tsinghua.edu.cn/simple scipy"
        ) from exc
    return loadmat(path, squeeze_me=True, struct_as_record=False)


def maybe_download(zip_path: Path) -> None:
    if is_valid_zip(zip_path):
        print(f"[INFO] Reusing existing zip: {zip_path}")
        return

    if zip_path.exists():
        print(f"[WARN] Existing file is not a valid zip, will re-download: {zip_path}")
        zip_path.unlink(missing_ok=True)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[Exception] = None
    for url in DOWNLOAD_URLS:
        try:
            print(f"[INFO] Downloading: {url}")
            urlretrieve(url, zip_path)
            if is_valid_zip(zip_path):
                print(f"[INFO] Downloaded to: {zip_path}")
                return
            print(f"[WARN] Downloaded file is not a valid zip from {url}")
            zip_path.unlink(missing_ok=True)
        except Exception as exc:
            last_error = exc
            print(f"[WARN] Download failed from {url}: {exc}")

    raise RuntimeError(
        "Failed to auto-download EgoHands zip. "
        "Please manually download an EgoHands zip and place it at: "
        f"{zip_path}\n"
        "Then run: python tools/prepare_egohands.py --data-root data/egohands --no-download"
    ) from last_error


def unzip(zip_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)

    candidates = [
        out_dir / "egohands_data-master",
        out_dir / "egohands_data",
        out_dir,
    ]
    for c in candidates:
        labelled = c / "_LABELLED_SAMPLES"
        if labelled.exists():
            return c

    raise FileNotFoundError(
        "Cannot find _LABELLED_SAMPLES after extraction. "
        "Please check zip contents."
    )


def _iter_ndarray_objects(obj) -> Iterable:
    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None

    if np is not None and isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for x in obj.flat:
                yield from _iter_ndarray_objects(x)
            return
        if obj.ndim == 2 and obj.shape[1] == 2:
            yield obj
            return
    if isinstance(obj, (list, tuple)):
        for x in obj:
            yield from _iter_ndarray_objects(x)


def extract_polygons_from_frame(frame_obj) -> List:
    """Extract all valid hand polygons from one EgoHands frame object."""
    polygons: List = []

    # Common EgoHands format: one MATLAB struct per frame with 4 hand fields.
    if hasattr(frame_obj, "__dict__"):
        for name in HAND_FIELDS:
            hand_poly = getattr(frame_obj, name, None)
            if hand_poly is None:
                continue
            for candidate in _iter_ndarray_objects(hand_poly):
                polygons.append(candidate)
        return polygons

    # Fallback for array/list representations.
    for candidate in _iter_ndarray_objects(frame_obj):
        polygons.append(candidate)
    return polygons


def extract_frame_polygons(polygons_obj, frame_count: int) -> List[List]:
    """Convert MATLAB polygons object into per-frame polygon list.

    Returns a list with length == frame_count, where each item contains
    zero or more polygons (Nx2 arrays) for that frame.
    """
    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None

    frames: List[List] = [[] for _ in range(frame_count)]

    if np is not None and isinstance(polygons_obj, np.ndarray):
        if polygons_obj.dtype == object:
            flat = list(polygons_obj.reshape(-1))
            candidates = flat
        else:
            candidates = [polygons_obj]
    elif isinstance(polygons_obj, (list, tuple)):
        candidates = list(polygons_obj)
    else:
        candidates = [polygons_obj]

    if len(candidates) < frame_count:
        candidates.extend([None] * (frame_count - len(candidates)))

    for i in range(frame_count):
        obj = candidates[i]
        if obj is None:
            continue
        frames[i] = extract_polygons_from_frame(obj)

    return frames


def polygon_to_bbox(poly) -> Optional[Tuple[float, float, float, float]]:
    try:
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
    except Exception:
        return None

    if len(xs) < 3 or len(ys) < 3:
        return None

    x1, y1 = min(xs), min(ys)
    x2, y2 = max(xs), max(ys)
    w, h = x2 - x1, y2 - y1
    if w <= 1 or h <= 1:
        return None
    return x1, y1, w, h


def collect_video_dirs(root_dir: Path) -> List[Path]:
    labelled_root = root_dir / "_LABELLED_SAMPLES"
    video_dirs = [p for p in sorted(labelled_root.iterdir()) if p.is_dir()]
    if not video_dirs:
        raise FileNotFoundError(f"No video dirs found in: {labelled_root}")
    return video_dirs


def split_train_val(items: List[Path], train_ratio: float) -> Tuple[List[Path], List[Path]]:
    if len(items) < 2:
        raise ValueError("Need at least 2 video folders to split train/val")
    n_train = max(1, int(len(items) * train_ratio))
    n_train = min(n_train, len(items) - 1)
    return items[:n_train], items[n_train:]


def build_coco(video_dirs: List[Path], data_root: Path) -> dict:
    images = []
    annotations = []
    categories = [{"id": 1, "name": "hand", "supercategory": "hand"}]

    ann_id = 1
    img_id = 1

    for video_dir in video_dirs:
        mat_path = video_dir / "polygons.mat"
        if not mat_path.exists():
            print(f"[WARN] Skip missing polygons: {mat_path}")
            continue

        mat = try_loadmat(mat_path)
        polygons = mat.get("polygons")
        if polygons is None:
            print(f"[WARN] Skip invalid polygons file: {mat_path}")
            continue

        frame_files = sorted(video_dir.glob("*.jpg"))
        if not frame_files:
            print(f"[WARN] Skip no frames in: {video_dir}")
            continue

        frame_polygons = extract_frame_polygons(polygons, len(frame_files))

        for i, img_path in enumerate(frame_files):
            rel_path = img_path.relative_to(data_root).as_posix()
            with Image.open(img_path) as im:
                w, h = im.size

            images.append(
                {
                    "id": img_id,
                    "file_name": rel_path,
                    "width": w,
                    "height": h,
                }
            )

            frame_polys = frame_polygons[i] if i < len(frame_polygons) else []

            for poly in frame_polys:
                bbox = polygon_to_bbox(poly)
                if bbox is None:
                    continue
                x, y, bw, bh = bbox
                segmentation = [float(v) for row in poly for v in row[:2]]
                if len(segmentation) < 6:
                    continue

                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": [x, y, bw, bh],
                        "area": float(bw * bh),
                        "iscrowd": 0,
                        "segmentation": [segmentation],
                    }
                )
                ann_id += 1

            img_id += 1

    return {
        "images": images,
        "annotations": annotations,
        "categories": categories,
        "info": {"description": "EgoHands converted to COCO"},
        "licenses": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare EgoHands as COCO-format hand detection dataset")
    parser.add_argument("--data-root", default="data/egohands", help="EgoHands target root")
    parser.add_argument("--zip-path", default="", help="Optional local zip path")
    parser.add_argument("--train-ratio", type=float, default=0.85, help="Train split ratio by video folders")
    parser.add_argument("--no-download", action="store_true", help="Do not auto-download; require existing zip")
    parser.add_argument(
        "--src-labelled-dir",
        default="",
        help="Path to extracted _LABELLED_SAMPLES directory; if set, skip zip download/unzip",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    raw_dir = data_root / "raw"
    ann_dir = data_root / "annotations"

    zip_path = Path(args.zip_path).resolve() if args.zip_path else data_root / "egohands_data.zip"
    labelled_to = raw_dir / "_LABELLED_SAMPLES"

    if args.src_labelled_dir:
        src_labelled = Path(args.src_labelled_dir).resolve()
        if not src_labelled.exists() or not src_labelled.is_dir():
            raise FileNotFoundError(f"Invalid --src-labelled-dir: {src_labelled}")
        if src_labelled.name != "_LABELLED_SAMPLES":
            raise ValueError("--src-labelled-dir must point to the _LABELLED_SAMPLES folder")

        raw_dir.mkdir(parents=True, exist_ok=True)
        if labelled_to.exists():
            shutil.rmtree(labelled_to)
        shutil.copytree(src_labelled, labelled_to)
    else:
        if args.no_download and not zip_path.exists():
            raise FileNotFoundError(f"Zip not found: {zip_path}")

        if not args.no_download:
            maybe_download(zip_path)

        dataset_root = unzip(zip_path, raw_dir)

        # Normalize expected layout to: data_root/raw/_LABELLED_SAMPLES/...
        labelled_from = dataset_root / "_LABELLED_SAMPLES"
        if labelled_from.resolve() != labelled_to.resolve():
            if labelled_to.exists():
                shutil.rmtree(labelled_to)
            shutil.copytree(labelled_from, labelled_to)

    video_dirs = collect_video_dirs(raw_dir)
    train_videos, val_videos = split_train_val(video_dirs, args.train_ratio)

    ann_dir.mkdir(parents=True, exist_ok=True)
    train_json = build_coco(train_videos, data_root)
    val_json = build_coco(val_videos, data_root)

    train_path = ann_dir / "instances_train.json"
    val_path = ann_dir / "instances_val.json"
    train_path.write_text(json.dumps(train_json, ensure_ascii=False), encoding="utf-8")
    val_path.write_text(json.dumps(val_json, ensure_ascii=False), encoding="utf-8")

    print("[DONE] EgoHands prepared.")
    print(f"[DONE] train videos: {len(train_videos)}, val videos: {len(val_videos)}")
    print(f"[DONE] train images: {len(train_json['images'])}, train anns: {len(train_json['annotations'])}")
    print(f"[DONE] val images: {len(val_json['images'])}, val anns: {len(val_json['annotations'])}")
    print(f"[DONE] annotations: {train_path} / {val_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
