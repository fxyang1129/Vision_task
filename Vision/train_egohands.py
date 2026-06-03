"""Convenience wrapper so `python train_egohands.py` works from project root."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parent / "tools" / "train_egohands.py"
    runpy.run_path(str(script), run_name="__main__")
