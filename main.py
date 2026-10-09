#!/usr/bin/env python3
"""Entry point for the Orange BliveClip command line (same parser as `blive-clip`).

Run with a subcommand, e.g.::

    python main.py fetch --live-id abcdef12-... --out-dir data --page-size 2000
"""

from __future__ import annotations

import sys

from app.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
