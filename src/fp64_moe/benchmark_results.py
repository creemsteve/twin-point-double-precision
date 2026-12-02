"""Helpers for keeping benchmark reports alongside local checkpoints."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import tempfile


def save_benchmark_result(output_dir: Path, name: str, result: dict) -> Path:
    """Save one timestamped JSON report in the configured checkpoints folder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    output = output_dir / f"{name}-{stamp}.json"
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=output_dir,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output
