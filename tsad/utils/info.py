"""
Info and log utilities.
"""

from __future__ import annotations

import sys
from pathlib import Path
import torch


class Logger:
    """Tee stdout into a UTF-8 log file. Terminal writes that fail to encode (e.g.
    Windows `cp1252` cannot represent `γ`, `σ`) are degraded with `errors='replace'`
    rather than raising — the log file always retains the correct characters. The file is appended to, so a
    restarted run continues its log."""

    def __init__(self, log_file: Path):
        self.terminal = sys.__stdout__
        self.log = open(log_file, "a", encoding="utf-8", buffering=1)

    def write(self, message: str):
        try:
            self.terminal.write(message)
        except UnicodeEncodeError:
            term_enc = getattr(self.terminal, "encoding", None) or "ascii"
            self.terminal.write(message.encode(term_enc, errors="replace").decode(term_enc))
        self.log.write(message)
        self.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def print_runtime_info(device) -> None:
    """Print basic runtime info in a compact research-style format."""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    print("=" * 60)
    print("New Experiment Workspace")
    print("=" * 60)
    print(f"Device      : {device} ({gpu})")
    print(f"PyTorch     : {torch.__version__}")
