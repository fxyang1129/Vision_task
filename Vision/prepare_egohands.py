"""Convenience wrapper so `python prepare_egohands.py` works from project root."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parent / "tools" / "prepare_egohands.py"
    runpy.run_path(str(script), run_name="__main__")
