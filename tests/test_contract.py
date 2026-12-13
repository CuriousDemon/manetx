from pathlib import Path
import subprocess
import sys

def test_api_registry():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "tools/check_api.py")], check=True)
