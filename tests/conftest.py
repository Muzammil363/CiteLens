import sys
from pathlib import Path

# Ensure project root is available to all tests
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
