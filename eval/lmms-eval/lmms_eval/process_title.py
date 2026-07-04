"""Set Linux process title for nvidia-smi / ps (via setproctitle / prctl)."""

from __future__ import annotations

import os


def set_process_title_from_env() -> None:
    """Rename this process if PROC_NAME or RLTR_PROC_NAME is set in the environment."""
    name = os.environ.get("PROC_NAME") or os.environ.get("RLTR_PROC_NAME")
    if not name:
        return

    rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK"))
    if rank not in (None, "", "-1", "0"):
        name = f"{name}-r{rank}"

    # Linux comm / nvidia-smi process name is limited to 15 bytes.
    name = name[:15]

    try:
        import setproctitle

        setproctitle.setproctitle(name)
    except ImportError:
        pass
