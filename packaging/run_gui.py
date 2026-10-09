"""Standalone entry point for PyInstaller packaging.

This script is used ONLY by the packaged executable, not during development.
It avoids the ``python -m app.gui`` pattern which doesn't work in frozen apps.
"""

import sys
from pathlib import Path

# Ensure the application root is on sys.path so ``app`` can be imported.
# In a PyInstaller --onedir build, the executable sits beside the _internal/
# or app/ directory depending on how we configure datas.
exe_dir = Path(__file__).resolve().parent
if exe_dir not in sys.path:
    sys.path.insert(0, str(exe_dir))

from app.gui.main import main

if __name__ == "__main__":
    sys.exit(main())
