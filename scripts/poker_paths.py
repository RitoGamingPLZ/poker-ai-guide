"""Single place that decides where datasets, checkpoints and exports live.

Not %TEMP%: that differs between terminals and agent sessions, and gets cleaned.
Override with the POKER_HOME environment variable.
"""

import os
from pathlib import Path

DATA_ROOT = Path(
    os.environ.get("POKER_HOME")
    or Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "poker-ai-guide"
)
