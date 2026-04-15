from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    target_dir = project_root / "Bioasq-TS-Guessing"
    if str(target_dir) not in sys.path:
        sys.path.insert(0, str(target_dir))
    runpy.run_path(target_dir / "main.py", run_name="__main__")
