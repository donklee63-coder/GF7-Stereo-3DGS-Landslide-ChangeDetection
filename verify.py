"""Validate the portable stage 1–5B and stage 9 audit archives."""
import runpy
from pathlib import Path


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "code" / "verify_lightweight.py"), run_name="__main__")
