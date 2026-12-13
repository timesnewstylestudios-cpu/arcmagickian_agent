"""Entry point for the Windows executable.

With no arguments it opens the Tkinter window on a ``workspace`` folder next
to the current directory. Any other arguments are the normal CLI.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    from arcmagickian.cli import main as cli_main

    if len(sys.argv) == 1:
        root = Path.cwd() / "workspace"
        root.mkdir(parents=True, exist_ok=True)
        sys.argv = [sys.argv[0], "gui", "--workspace", str(root)]
    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
